// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Consecutive four-row exchanges with the two receive sites in collective.py.
// One connection per link stays open throughout. Each sender gathers 42
// columns locally and targets alternating helper pairs on its ring peers.
#include "api/dataflow/dataflow_api.h"
#if TP_CHUNK
#include "prompt_admission.hpp"
#endif
#if SENDER
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#endif

#if TP_OWNER
#include "prompt_owner_sender.hpp"
#else
void kernel_main() {
    constexpr uint32_t payload = 42 * 2048;
    constexpr uint32_t chunk = get_compile_time_arg_val(0);
    constexpr uint32_t chunks = (payload + chunk - 1) / chunk;
    const uint32_t buffer = get_arg_val<uint32_t>(0);
    const uint32_t recv = get_arg_val<uint32_t>(1);
    const uint32_t even = get_arg_val<uint32_t>(2);
    const uint32_t odd = get_arg_val<uint32_t>(3);
    const uint32_t link = get_arg_val<uint32_t>(4);
    const uint32_t lo = get_arg_val<uint32_t>(5);
    const uint32_t hi = get_arg_val<uint32_t>(6);
    auto* local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
#if !WORKER_PAIRS
    auto* remote = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv);
#if STRIPE_PAIRS
    const uint32_t partner_gate = get_arg_val<uint32_t>(11);
    const uint32_t parity = get_arg_val<uint32_t>(12);
    auto* paired = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
#endif
#endif
    const auto announce = [&](uint32_t index) {
#if !WORKER_PAIRS
#if STRIPE_PAIRS
        // Even ranks deposited this row here. Odd ranks used the sibling
        // site. The sibling signals once every one of those packets landed.
        noc_semaphore_wait(remote, (1 + parity) * chunks);
        noc_semaphore_wait(paired, 1);
        noc_semaphore_set(paired, 0);
#else
        noc_semaphore_wait(remote, 3 * chunks);
#endif
        noc_semaphore_set(remote, 0);
#endif
        const uint32_t ready = get_semaphore(index + link);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 1);
        noc_semaphore_set_multicast(ready, get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, ready), 100);
        noc_async_write_barrier();
    };
#if SENDER
#if WORKER_PAIRS
    static_assert(chunks == 21 && chunk == 4096);
#if TP_LEAD
    static_assert(!TP_DUAL && EARLY_ROWS && TP_LEAD < 21);
#endif
#if TP_ORDER
    // Every packet must be visible before permuting the order.
#if TP_LEAD || TP_CHUNK
#error "Prompt order is incompatible with partial packet release"
#endif
    static_assert(!TP_DUAL);
#endif
#if TP_BALANCE || TP_ORDER
    const uint32_t rank = (buffer - get_arg_val<uint32_t>(7)) / 4096;
#endif
#if TP_ROTATE
    constexpr uint32_t suffix = 57;
#else
    constexpr uint32_t suffix = 36;
#endif
#if TP_CYCLES
    static_assert(!TP_DUAL && GROUPS <= 8);
    const uint32_t timer = get_arg_val<uint32_t>(suffix);
    size_t arg = suffix + 1;
#else
    size_t arg = suffix;
#endif
#elif PAIRED
    const uint32_t destinations[] = {even, get_arg_val<uint32_t>(8), odd, get_arg_val<uint32_t>(9)};
    size_t arg = STRIPE_PAIRS ? 13 : 11;
#else
    size_t arg = 7;
#endif
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
#if TP_DUAL
    static_assert(PAIRED && OVERLAP_ROWS);
    // The two data movers use independent NoCs, connection state and
    // packet header banks. Publish a row only when both are finished.
    constexpr uint32_t depth = chunks < 12 ? chunks : 12;
    static_assert(depth <= NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType);
    volatile PACKET_HEADER_TYPE* headers[depth];
    for (uint32_t i = 0; i < depth; ++i) {
        headers[i] = PacketHeaderPool::allocate_header();
    }
    auto* completed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    auto& conn = TP_REVERSE ? fabric.get_backward_connection() : fabric.get_forward_connection();
#else
    constexpr uint32_t depth = chunks < 4 ? chunks : 4;
    volatile PACKET_HEADER_TYPE* forward[depth];
    volatile PACKET_HEADER_TYPE* backward[depth];
    for (uint32_t h = 0; h < depth; ++h) {
        forward[h] = PacketHeaderPool::allocate_header();
        backward[h] = PacketHeaderPool::allocate_header();
    }
#endif
    fabric.open_finish();
    for (uint32_t row = 0; row < 4 * GROUPS; ++row) {
#if WORKER_PAIRS
        const uint32_t source = get_arg_val<uint32_t>(7) + (row % 4) * payload;
        const uint32_t row_slot = buffer + (row % 4) * 4 * chunk;
        const uint32_t gate_address = get_arg_val<uint32_t>(32 + (row % 4));
#else
#if PAIRED
        const uint32_t coordinator = destinations[row % 4];
#if STRIPE_PAIRS
        const uint32_t xy = destinations[(row % 4) ^ parity];
#else
        const uint32_t xy = coordinator;
#endif
        const uint32_t source = get_arg_val<uint32_t>(7) + (row % (OVERLAP_ROWS ? 4 : 2)) * payload;
#else
        const uint32_t xy = row % 2 ? odd : even;
        const uint32_t source = buffer;
#endif
#if STRIPE_PAIRS
        const uint64_t sem = safe_get_noc_addr(xy & 255, xy >> 8, parity ? partner_gate : recv, 0);
#else
        const uint64_t sem = safe_get_noc_addr(xy & 255, xy >> 8, recv, 0);
#endif
#endif
#if TP_CYCLES
        auto* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(60)) + row * 8;
        uint32_t fwd = 0, bwd = 0;
        stamps[0] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
        // In the four-row schedule, row 1 uses the row 0 signal.
        // Rows 2 and 3 each require the corresponding earlier receive.
#if TP_CHUNK
        prompt_admission::Window window;
#endif
#if TP_LEAD || TP_CHUNK
        volatile tt_l1_ptr uint32_t* release = nullptr;
#endif
        if (EARLY_ROWS || !PAIRED || row % 2 == 0 || (OVERLAP_ROWS && row % 4 == 3)) {
            auto* gate = (OVERLAP_ROWS && row % 4 == 2)
                             ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4))
                             : local;
#if WORKER_PAIRS
#if TP_ALT_GATE
            // The first few workers can publish the next row zero
            // before the current row's permit reaches its full count.
            if (row % 8 == 4) {
                gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            }
#endif
            // Incoming packets can beat our local launch. Keep row 1 ACKs
            // on another counter so they cannot masquerade as deposits.
            if (row % 4 == 3) {
                gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
            }
#endif
#if EARLY_ROWS
            if (row % 4 == 1) {
                gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            }
#endif
#if TP_DUAL
            // Monotone launch-local counters let both RISCs observe all
            // deposits. The ordinary paired helper shares semaphore 6
            // between the initial deposit and the second ACK. The first
            // cannot be acknowledged until both directions have sent.
            const uint32_t round = row / 4;
            const uint32_t occurrences = (!WORKER_PAIRS && gate == local) ? 2 * round + 1 + (row % 4 == 3) : round + 1;
            noc_semaphore_wait_min(gate, 42 * occurrences);
#elif TP_CHUNK
            release = gate;
            noc_semaphore_wait_min(gate, window.required);
#elif TP_LEAD
            // Each of the first TP_LEAD packets requires both of its
            // workers. The other arrivals total less than 64. The same
            // prefix handles payload deposits and consumption ACKs.
            release = gate;
            noc_semaphore_wait_min(gate, 2 * TP_LEAD * 64);
#else
            noc_semaphore_wait(gate, 42);
            noc_semaphore_set(gate, 0);
#endif
        }
#if TP_CYCLES
        stamps[1] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
#if TP_ORDER
        uint32_t dest_packet = (TP_ORDER & 1) ? 5 * rank : 0;
#endif
#if TP_DUAL && TP_STATEFUL
        // A row has no intervening NoC operations besides fabric sends.
        // Restore command state after the previous row's notification.
        conn.setup_stateful_send_cmd_bufs();
#endif
        for (uint32_t c = 0; c < chunks; ++c) {
#if TP_CHUNK
            if (c == window.end) {
                window.advance();
                if (window.end >= chunks) {
                    noc_semaphore_wait(release, window.required);
                    noc_semaphore_set(release, 0);
                } else {
                    noc_semaphore_wait_min(release, window.required);
                }
            }
#elif TP_LEAD
            if (c == TP_LEAD) {
                noc_semaphore_wait(release, 2 * TP_LEAD * 64 + (42 - 2 * TP_LEAD));
                noc_semaphore_set(release, 0);
            }
#endif
#if TP_ORDER
            // Rank staggering and a coprime stride spread traffic
            // among worker pairs. Both endpoints use the same packet.
            const uint32_t packet = dest_packet;
            dest_packet += (TP_ORDER & 2) ? 5 : 1;
            if (dest_packet >= chunks) {
                dest_packet -= chunks;
            }
#else
            const uint32_t packet = c;
#endif
            const uint32_t h = c % depth;
            const uint32_t size = c + 1 < chunks ? chunk : payload - c * chunk;
#if WORKER_PAIRS
#if TP_ROTATE
            const uint32_t first = (row & 4) ? 36 : 11;
#else
            constexpr uint32_t first = 11;
#endif
            const uint32_t xy = get_arg_val<uint32_t>(first + packet);
            const uint64_t sem = safe_get_noc_addr(xy & 255, xy >> 8, gate_address, 0);
            const uint64_t dest = safe_get_noc_addr(xy & 255, xy >> 8, row_slot, 0);
#else
            const uint64_t dest = safe_get_noc_addr(xy & 255, xy >> 8, buffer + chunk * c, 0);
#endif
#if TP_BALANCE
            const uint32_t phase = ((TP_BALANCE & 1) ? row : 0) ^ ((TP_BALANCE & 2) ? rank : 0);
            const uint8_t hops = (link ^ c ^ phase) & 1 ? 1 : 2;
#else
            const uint8_t hops = (link + c) % 2 ? 1 : 2;
#endif
            // The boundary flush retires all writes using the previous
            // header bank. No further flush is needed within the bank.
            if (c >= depth && (!(GROUP_WRITES || TP_DUAL) || h == 0)) {
                noc_async_writes_flushed();
            }
            const auto op = tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dest, sem, 1, true};
#if TP_DUAL
            const uint8_t count = TP_REVERSE ? 3 - hops : hops;
            headers[h]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, count});
            headers[h]->to_noc_fused_unicast_write_atomic_inc(op, size);
            conn.wait_for_empty_write_slot();
#if TP_STATEFUL
            conn.send_current_slot_stateful_non_blocking(source + chunk * packet, size, (uint32_t)headers[h]);
#else
            conn.send_current_slot_non_blocking(source + chunk * packet, size, (uint32_t)headers[h]);
#endif
#else
            forward[h]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            backward[h]->to_chip_multicast(
                tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(3 - hops)});
            forward[h]->to_noc_fused_unicast_write_atomic_inc(op, size);
            backward[h]->to_noc_fused_unicast_write_atomic_inc(op, size);
            auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* header) {
#if TP_CYCLES == 2
                auto started = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
                conn.wait_for_empty_write_slot();
#if TP_CYCLES == 2
                auto elapsed = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - started;
                if (header == forward[h]) {
                    fwd += elapsed;
                } else {
                    bwd += elapsed;
                }
#endif
                conn.send_payload_without_header_non_blocking_from_address(source + chunk * packet, size);
                conn.send_payload_flush_non_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
            };
            send(fabric.get_forward_connection(), forward[h]);
            send(fabric.get_backward_connection(), backward[h]);
#endif
        }
#if TP_CYCLES
        stamps[2] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
        noc_async_writes_flushed();
#if TP_CYCLES
        stamps[3] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
#if TP_DUAL
        // Only the forward RISC performs remote or multicast notification.
        // The local completion marker is never reset during the launch.
        if constexpr (TP_REVERSE) {
            noc_semaphore_set(completed, row + 1);
            continue;
        }
        noc_semaphore_wait_min(completed, row + 1);
#endif
#if WORKER_PAIRS
        // Workers may consume earlier rows while this sender is in flight.
        // Only the fourth row needs to fence reuse of the outgoing buffer.
        if (row % 4 == 3) {
            announce(7);
        }
#elif PAIRED
        // Each receiver announces arrival only after its local payload
        // has been sent. This protects both the source and ready slots.
        noc_semaphore_inc(get_noc_addr(coordinator & 255, coordinator >> 8, get_semaphore(6)), 1);
#else
        if (row % 2) {
            noc_semaphore_inc(get_noc_addr(odd & 255, odd >> 8, get_semaphore(6)), 1);
        } else {
            announce(7);
        }
#endif
#if TP_CYCLES
        stamps[4] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        stamps[5] = fwd;
        stamps[6] = bwd;
        stamps[7] = row + 1;
#endif
    }
    fabric.close();
#if TP_CYCLES
    const InterleavedAddrGen<true> out = {.bank_base_address = timer, .page_size = 128};
    for (uint32_t group = 0; group < GROUPS; group++) {
        noc_async_write_page(84 + link * 8 + group, out, get_write_ptr(60) + group * 128);
    }
    noc_async_write_barrier();
#endif
#else
#if STRIPE_PAIRS
    const uint32_t helper = get_arg_val<uint32_t>(10);
    const bool second = helper >= 4;
    const uint32_t partner = get_arg_val<uint32_t>((second ? 2 : 8) + ((helper % 4) / 2));
    auto* other = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(partner_gate);
    const auto relay_arrivals = [&]() {
        noc_semaphore_wait(other, (2 - parity) * chunks);
        noc_semaphore_set(other, 0);
        noc_semaphore_inc(get_noc_addr(partner & 255, partner >> 8, get_semaphore(4)), 1);
    };
#endif
    for (uint32_t i = 0; i < (PAIRED ? 1 : 2) * GROUPS; ++i) {
#if STRIPE_PAIRS
        // Process both rows in the same order at the two sites. The second
        // must release the first before waiting on its local coordinator.
        if (second) {
            relay_arrivals();
        }
#endif
        // Wait for local send completion as well as the three remote
        // payloads before letting the workers reuse the outgoing slot.
        noc_semaphore_wait(local, 1);
        noc_semaphore_set(local, 0);
#if PAIRED
        announce(get_arg_val<uint32_t>(10) < 4 ? 7 : 2);
#if STRIPE_PAIRS
        if (!second) {
            relay_arrivals();
        }
#endif
#else
        announce(2);
#endif
    }
#endif
}
#endif
