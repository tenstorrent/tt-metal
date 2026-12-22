// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "../d2d_send.h"
#include "../persistent.h"
#include <cstdint>

// The persistent op's partials out to the requester, on one fabric sender core per link (see persistent.h for
// the iteration protocol). The op does no cross-chip reduce: every chip sends its partial row straight to the
// requesting chips, which sum the partials of every chip themselves (persistent_moe_request). Link L's
// sender carries the row's L-th part -- its output cores own those columns, and stage their partials here,
// in column order, in the iteration's half of the staging -- to sum core L of every chip of the iteration's
// requester (the control core writes the requester into this core's source ring before the go): into this
// chip's slot of that core's partials buffer, then +1 on this chip's flag word after the slots (0 -> 1, the ready
// flag), fused into the slot's last packet after its write, so it counts only once the slot has
// landed. Every sub-part's packets go out back to back (a ring of headers). The requester clears its flags
// once it has summed them, before it sends its next request, so a slot is free whenever a row of that
// requester is sent.
//
// The senders are their own stage, a row behind the worker grid: they report ready on FE_SEM_READY (the
// control core's reduce-stage count), which the grid's go for iteration i waits on for iteration i - 2, so
// the staging half a row is sent from is refilled only after it has left.
//
// The link-0 sender also carries the sharded router's candidate exchange (router_reduce.cpp, num_exchange_routes >
// 0): the reducer leaves this chip's candidates of each routed row in its slot of the row's requester's candidate
// slots here and bumps the ready count; whenever this kernel waits, it forwards every candidate slot it has not yet
// forwarded -- the slots of this chip tagged here (a nonzero first word), once as many are tagged as the ready count
// says have landed -- along the whole-mesh branches to the same slot of every other chip's route merge core, each slot
// one fused write + increment of that core's sem_router per branch, then untags it and bumps the reducer's forwarded
// count. The router stage runs ahead of the grid and this stage a row behind it, so it is idle on its own work when
// candidates come.
//
// Compile-time args:
//   0: my_chip (this chip's slot in the requesters' partials buffers)   1: part_bytes (this link's part of a
//   row, its output cores' partials together; sub_parts sum cores' worth of columns, each its own packet)   2:
//   sem_ar_ready   3: sem_go   4: cb_scratch (the staging, at the scratch address)   5: num_requesters   6: max_payload
//   (fabric packet bytes)   7: num_slots (chips, the slots of a partials buffer)   8: cand_slot_bytes   9: sem_router
//   (on the route merge) 10: sub_parts (the requester's sum cores per link: this link's part of a row splits evenly
//   over them)   11: rows (the op's block rows: a one-row request's partial is row 0 of each sub-part's (rows x 32)
//   tiles, compacted in place and sent as a one-row slot, its flag where a block's goes; see persistent.h kFeHdrRows)
//
// FE_NATIVE_ONE_ROW: a one-row request runs in one-row tiles, whose partial the writers stage compacted at the front
// of the iteration's half (one_row_sub_bytes per sum core), so it goes out as it sits.
//
// Runtime args: num_cores (this link's output cores), the source ring's address, then per requester: the
// connection its sends leave by, its partials buffer address, this link's sub_parts sum cores' NoC xs, then ys,
// its number
// of routes and the routes (d2d_send.h); then num_exchange_routes (0 off link 0) and, with an exchange, the
// candidate slots address, the route merge's and the reducer's NoC x and y, the ready count address (on this
// core), the reducer's forwarded count address, and per exchange route its connection and the route; then
// num_connections (one per direction the partials or the candidates leave in) and the fabric connections.

constexpr uint32_t my_chip = get_compile_time_arg_val(0);
constexpr uint32_t part_bytes = get_compile_time_arg_val(1);
constexpr uint32_t sem_ar_ready_id = get_compile_time_arg_val(2);
constexpr uint32_t sem_go_id = get_compile_time_arg_val(3);
constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(4);
constexpr uint32_t num_requesters = get_compile_time_arg_val(5);
constexpr uint32_t max_payload = get_compile_time_arg_val(6);
constexpr uint32_t num_slots = get_compile_time_arg_val(7);
constexpr uint32_t cand_slot_bytes = get_compile_time_arg_val(8);
constexpr uint32_t sem_router_id = get_compile_time_arg_val(9);
constexpr uint32_t sub_parts = get_compile_time_arg_val(10);
constexpr uint32_t sub_bytes = part_bytes / sub_parts;
constexpr uint32_t block_rows = get_compile_time_arg_val(11);
// A one-row request's sub-part: row 0 of each 32-column tile's two faces, 32 B each, every 32 * block_rows B.
constexpr uint32_t row_chunk_bytes = 32;
constexpr uint32_t one_row_sub_bytes = sub_bytes / block_rows;
constexpr uint32_t kMaxExchangeRoutes = 4;
// The partials' header ring: with the exchange's kMaxExchangeRoutes, within a RISC's pool headers (12 on Blackhole,
// 8 on Wormhole: 6 and 4).
constexpr uint32_t kPoolHeadersPerRisc = NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType;
static_assert(kPoolHeadersPerRisc > kMaxExchangeRoutes, "no packet headers left for the partials' sends");
constexpr uint32_t kSendHeaders =
    kPoolHeadersPerRisc - kMaxExchangeRoutes < 6u ? kPoolHeadersPerRisc - kMaxExchangeRoutes : 6u;
constexpr uint32_t kStopBit = 0x80000000u;

void kernel_main() {
    size_t arg_idx = 0;
    const uint32_t num_cores = get_arg_val<uint32_t>(arg_idx++);
    auto* source = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg_idx++));
    uint32_t connection[num_requesters];
    uint32_t partials_addr[num_requesters];
    uint32_t sum_x[num_requesters][sub_parts];
    uint32_t sum_y[num_requesters][sub_parts];
    uint32_t route_args[num_requesters];
    uint32_t num_routes[num_requesters];
    for (uint32_t k = 0; k < num_requesters; ++k) {
        connection[k] = get_arg_val<uint32_t>(arg_idx++);
        partials_addr[k] = get_arg_val<uint32_t>(arg_idx++);
        for (uint32_t p = 0; p < sub_parts; ++p) {
            sum_x[k][p] = get_arg_val<uint32_t>(arg_idx++);
        }
        for (uint32_t p = 0; p < sub_parts; ++p) {
            sum_y[k][p] = get_arg_val<uint32_t>(arg_idx++);
        }
        num_routes[k] = get_arg_val<uint32_t>(arg_idx++);
        route_args[k] = arg_idx;
        arg_idx += num_routes[k] * kD2DRouteArgs;
    }
    uint32_t cand_addr = 0;
    uint32_t merge_x = 0;
    uint32_t merge_y = 0;
    uint32_t reducer_x = 0;
    uint32_t reducer_y = 0;
    volatile tt_l1_ptr uint32_t* cand_ready = nullptr;
    uint32_t forwarded_addr = 0;
    // The candidate slots this chip fills: its own, or (FE_COL_ROUTER) its mesh row's FE_COL_ROUTER virtual chips',
    // each from its own reducer.
#if defined(FE_COL_ROUTER)
    constexpr uint32_t kOwnSlots = FE_COL_ROUTER;
#else
    constexpr uint32_t kOwnSlots = 1;
#endif
    uint32_t own_vc0 = my_chip;
    uint32_t own_reducer_xy[kOwnSlots];
    const uint32_t num_exchange_routes = get_arg_val<uint32_t>(arg_idx++);
    uint32_t exchange_connection[kMaxExchangeRoutes];
    D2DRoute exchange_route[kMaxExchangeRoutes];
    if (num_exchange_routes > 0u) {
        cand_addr = get_arg_val<uint32_t>(arg_idx++);
        merge_x = get_arg_val<uint32_t>(arg_idx++);
        merge_y = get_arg_val<uint32_t>(arg_idx++);
        reducer_x = get_arg_val<uint32_t>(arg_idx++);
        reducer_y = get_arg_val<uint32_t>(arg_idx++);
        cand_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg_idx++));
        forwarded_addr = get_arg_val<uint32_t>(arg_idx++);
#if defined(FE_COL_ROUTER)
        own_vc0 = get_arg_val<uint32_t>(arg_idx++);
        for (uint32_t v = 0; v < kOwnSlots; ++v) {
            own_reducer_xy[v] = get_arg_val<uint32_t>(arg_idx++);
        }
#endif
        for (uint32_t r = 0; r < num_exchange_routes; ++r) {
            exchange_connection[r] = get_arg_val<uint32_t>(arg_idx++);
            exchange_route[r] = read_d2d_route(arg_idx);
        }
    }
    const uint32_t num_connections = get_arg_val<uint32_t>(arg_idx++);
    tt::tt_fabric::RoutingPlaneConnectionManager fabric_connection;
    open_connections(fabric_connection, num_connections, arg_idx);
    // The partials' packets: each sub-part is one fused write + flag increment per route, issued back to back.
    D2DHeaderRing<kSendHeaders> send_headers;
    send_headers.init();
    const uint32_t staging_addr = get_write_ptr(cb_scratch_id);

    // The candidate exchange: one header per route, built once (route, sem_router increment, payload size), so a
    // forward is one fused write + increment packet per route. Flush at the destination router: local writes and
    // atomics leave the router on separate command buffers, and route_merge's tagged == counted loop requires the
    // slot write to have landed when sem_router counts it.
    namespace fabric_api = tt::tt_fabric::mesh::experimental;
    using tt::tt_fabric::common::experimental::UnicastFusedAtomicIncUpdateMask;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* exchange_header[kMaxExchangeRoutes];
    for (uint32_t r = 0; r < num_exchange_routes; ++r) {
        const D2DRoute& route = exchange_route[r];
        exchange_header[r] = PacketHeaderPool::allocate_header();
        fabric_api::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
            exchange_header[r],
            route.dst_chip,
            route.dst_mesh,
            route.range,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(merge_x, merge_y, cand_addr, 0),
                safe_get_noc_addr(merge_x, merge_y, get_semaphore(sem_router_id), 0),
                1,
                true /*flush*/},
            cand_slot_bytes);
    }

    // This chip's slot v of requester k's candidates, here as on the route merges.
    auto own_slot = [&](uint32_t k, uint32_t v = 0) {
        return cand_addr + (k * num_slots + own_vc0 + v) * cand_slot_bytes;
    };
#if !defined(FE_COL_ROUTER)
    own_reducer_xy[0] = (reducer_x << 16) | reducer_y;
#endif
    if (num_exchange_routes > 0u) {
        // Untagged: the scratch comes uninitialized.
        for (uint32_t k = 0; k < num_requesters; ++k) {
            for (uint32_t v = 0; v < kOwnSlots; ++v) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(own_slot(k, v)) = 0u;
            }
        }
        asm volatile("fence" ::: "memory");
    }
    // Forwards every candidate slot the reducer has left here and this kernel has not yet forwarded.
    uint32_t num_forwarded = 0;
    auto pump = [&]() {
        if (num_exchange_routes > 0u) {
            invalidate_l1_cache();
            const uint32_t ready = *cand_ready;
            if (ready == num_forwarded) {
                return;
            }
            // The tagged slots are the ones written or being written; once as many are tagged as have been counted
            // past the forwarded ones, every tagged one has landed whole.
            uint32_t tagged_mask = 0;
            uint32_t tagged = 0;
            for (uint32_t k = 0; k < num_requesters; ++k) {
                for (uint32_t v = 0; v < kOwnSlots; ++v) {
                    if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(own_slot(k, v)) != 0u) {
                        tagged_mask |= 1u << (k * kOwnSlots + v);
                        ++tagged;
                    }
                }
            }
            if (tagged != ready - num_forwarded) {
                return;
            }
            while (tagged_mask != 0u) {
                DeviceZoneScopedN("FE_RED_EXCHANGE");
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(tagged_mask));
                tagged_mask &= tagged_mask - 1u;
                const uint32_t k = bit / kOwnSlots;
                const uint32_t v = bit % kOwnSlots;
                const uint32_t slot = own_slot(k, v);
                // The headers are rewritten in place, so the previous forward's (and the partials') must have left.
                noc_async_writes_flushed();
#if defined(FE_EXCHANGE_IDLE)
                // FE_EXCHANGE_IDLE: this chip's slots are all padding, which no merge reads.
                const uint32_t num_sends = 0;
#else
                const uint32_t num_sends = num_exchange_routes;
#endif
                for (uint32_t r = 0; r < num_sends; ++r) {
#if defined(FE_CAND_FLAG)
                    // The slot's own completion flag (see compute_expert_ids.cpp) rather than sem_router.
                    tt::tt_fabric::common::experimental::populate_unicast_fused_atomic_inc_fields<
                        static_cast<UnicastFusedAtomicIncUpdateMask>(
                            static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::WriteDstAddr) |
                            static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::SemaphoreAddr))>(
                        exchange_header[r],
                        cand_slot_bytes,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            safe_get_noc_addr(merge_x, merge_y, slot, 0),
                            safe_get_noc_addr(merge_x, merge_y, slot + FE_CAND_FLAG * 4u, 0),
                            0,
                            true /*flush*/});
#else
                    tt::tt_fabric::common::experimental::populate_unicast_fused_atomic_inc_fields<
                        UnicastFusedAtomicIncUpdateMask::WriteDstAddr>(
                        exchange_header[r],
                        cand_slot_bytes,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            safe_get_noc_addr(merge_x, merge_y, slot, 0), 0, 0, true /*flush*/});
#endif
                    // Order header L1 stores and the EDM slot's L1 writes before the EDM stream-register credit on
                    // write_at_cmd_buf.
                    asm volatile("fence" ::: "memory");
                    auto* sender = &fabric_connection.get(exchange_connection[r]).sender;
                    sender->wait_for_empty_write_slot();
                    sender->send_payload_without_header_non_blocking_from_address(slot, cand_slot_bytes);
                    sender->send_payload_blocking_from_address(
                        reinterpret_cast<uint32_t>(exchange_header[r]), sizeof(PACKET_HEADER_TYPE));
                }
                // The slot's bytes have landed in the EDMs; untagged here, it waits for the requester's next row.
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot) = 0u;
                asm volatile("fence" ::: "memory");
                ++num_forwarded;
                noc_semaphore_inc(
                    get_noc_addr(own_reducer_xy[v] >> 16, own_reducer_xy[v] & 0xFFFFu, forwarded_addr), 1);
                noc_async_atomic_barrier();
            }
        }
    };

    auto* ar_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ar_ready_id));
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go_id));
    uint32_t iter = 0;
    for (;; ++iter) {
        if (iter > 0) {
            noc_semaphore_inc(get_noc_addr(FE_CTRL_X, FE_CTRL_Y, get_semaphore(FE_SEM_READY)), 1);
            noc_async_atomic_barrier();
        }
        uint32_t v;
        do {
            pump();
            invalidate_l1_cache();
            v = *go;
        } while ((v & ~kStopBit) < iter + 1u);
        if ((v & kStopBit) != 0u) {
            break;
        }

        {
            DeviceZoneScopedN("FE_RED_PARTIALS_WAIT");
            while (true) {
                pump();
                invalidate_l1_cache();
                if (*ar_ready >= num_cores * (iter + 1u)) {
                    break;
                }
            }
        }
        invalidate_l1_cache();
        const uint32_t entry = source[iter % kFeSourceRing];
        const uint32_t k = entry & 0xFFu;
        const bool one_row = block_rows > 1u && (entry >> 8) == 1u;
        const uint32_t src = staging_addr + (iter & 1u) * part_bytes;
        auto send = [&](uint32_t sub_stride, uint32_t send_bytes) {
            // Every sum core of the requester holds its own columns' slots, at the same address; the flags follow a
            // block's slots whatever the request's rows.
            const uint32_t slot = partials_addr[k] + my_chip * send_bytes;
            const uint32_t flag = partials_addr[k] + num_slots * sub_bytes + my_chip * 4u;
            auto* sender = &fabric_connection.get(connection[k]).sender;
            size_t idx = route_args[k];
            send_headers.reset();
            for (uint32_t r = 0; r < num_routes[k]; ++r) {
                const D2DRoute route = read_d2d_route(idx);
                // A route of a requester whose sends split (a requester column): its own connection.
                auto* route_sender = route.conn != 0u ? &fabric_connection.get(route.conn - 1u).sender : sender;
                for (uint32_t p = 0; p < sub_parts; ++p) {
                    d2d_send_flagged<max_payload>(
                        route_sender,
                        send_headers,
                        route,
                        src + p * sub_stride,
                        send_bytes,
                        sum_x[k][p],
                        sum_y[k][p],
                        slot,
                        flag);
                }
            }
        };
        DeviceZoneScopedN("FE_RED_SEND");
        if (!one_row) {
#ifdef FE_RED_DEBUG_DIV
            send(sub_bytes, sub_bytes / FE_RED_DEBUG_DIV);
#else
            send(sub_bytes, sub_bytes);
#endif
        } else {
#if defined(FE_NATIVE_ONE_ROW)
            // Staged in one-row tiles: sum core p's columns at p * one_row_sub_bytes. (A marker zone in FE_RED_SEND.)
            DeviceZoneScopedN("FE_RED_SEND_1R");
            send(one_row_sub_bytes, one_row_sub_bytes);
#else
            // Each sub-part's row 0, compacted to the front of the sub-part (in place, front to back: chunk c moves
            // from c * block_rows to c, never past one not yet moved).
            {
                DeviceZoneScopedN("FE_RED_COMPACT");
                invalidate_l1_cache();
                for (uint32_t p = 0; p < sub_parts; ++p) {
                    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + p * sub_bytes);
                    for (uint32_t c = 1; c < one_row_sub_bytes / row_chunk_bytes; ++c) {
                        for (uint32_t w = 0; w < row_chunk_bytes / 4u; ++w) {
                            words[c * (row_chunk_bytes / 4u) + w] = words[c * block_rows * (row_chunk_bytes / 4u) + w];
                        }
                    }
                }
            }
            send(sub_bytes, one_row_sub_bytes);
#endif
        }
        // The staging half is refilled two iterations on, so every packet has to have left it.
        noc_async_writes_flushed();
    }
    // The router stage ran every iteration a row ahead, so its last candidates may still be waiting here.
    if (num_exchange_routes > 0u) {
        while (num_forwarded < iter * kOwnSlots) {
            pump();
        }
        *cand_ready = 0;
    }
    noc_async_write_barrier();
    close_connections(fabric_connection);
}
