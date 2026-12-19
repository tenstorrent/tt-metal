// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// TP4 prefill. Adapted from GPT-OSS boundary_sender.cpp for streamed
// DRAM rows and disjoint receive workers holding statically allocated CBs.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "../markers.hpp"
#ifdef NEMO_MOE_SENDER_STALLS
#include "../../moe/prompt/sender_stalls.hpp"
#endif

void kernel_main() {
#ifdef NEMO_MOE_SENDER_STALLS
    MoeSenderStalls stamps;
#else
    Markers stamps;
#endif
    stamps.clear_totals(0);
    stamps.mark(0);
#ifdef MOE_PAYLOAD
    constexpr uint32_t payload_pages = 4;
#else
    constexpr uint32_t payload_pages = 3;
#endif
    constexpr uint32_t payload_bytes = payload_pages * 2048;
    constexpr uint32_t workers = get_compile_time_arg_val(0), chunk = get_compile_time_arg_val(1);
    uint32_t rank = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    uint32_t sync = get_arg_val<uint32_t>(2), sx = get_arg_val<uint32_t>(3), sy = get_arg_val<uint32_t>(4);
    size_t arg = 5 + workers;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* hdr[2] = {PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    auto& fwd = fabric.get_forward_connection();
    auto& bwd = fabric.get_backward_connection();
    fabric.open_finish();
    auto registered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    noc_semaphore_wait(registered, workers);
    stamps.mark(1);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync);
    constexpr uint32_t link = get_compile_time_arg_val(2), links = get_compile_time_arg_val(3);
    const uint32_t base = get_write_ptr(4) + rank * payload_bytes;
#if defined(NEMO_DSA_PUBLISH) || defined(NEMO_MOE_PUBLISH) || defined(NEMO_GDP_PUBLISH)
#define NEMO_BATCH_PUBLISH
    // Consecutive rows on one link occupy contiguous slots in CB15.
    // No batch crosses a 64-row panel, a heartbeat or the CB ring end.
#ifdef NEMO_MOE_PUBLISH
    constexpr uint32_t batch = NEMO_MOE_PUBLISH;
    static_assert(links == 2 && 32 % batch == 0 && payload_pages == 4 && NEMO_MOE_WINDOW == 128);
#elif defined(NEMO_GDP_PUBLISH)
    constexpr uint32_t batch = NEMO_GDP_PUBLISH;
    static_assert(links == 2 && 32 % batch == 0 && payload_pages == 3 && workers == 32);
#else
    constexpr uint32_t batch = NEMO_DSA_PUBLISH;
    static_assert(links == 2 && 32 % batch == 0 && payload_pages == 3);
#endif
    uint64_t local[batch];
#endif
    constexpr uint32_t burst = 32;
#ifdef NEMO_MOE_SENDER_STALLS
    static_assert(workers == 16 && links == 2 && payload_pages == 4 && NEMO_MOE_WINDOW == 128 && batch == 4);
#endif
#ifdef NEMO_HEARTBEAT_LEAD
    static_assert(workers == 32 && links == 2 && payload_pages == 3);
    static_assert(NEMO_HEARTBEAT_LEAD > 0 && NEMO_HEARTBEAT_LEAD < burst);
#ifdef NEMO_BATCH_PUBLISH
    static_assert(NEMO_HEARTBEAT_LEAD % batch == 0);
#endif
    // Only helpers receive row notifications, in the first 16 lines of
    // CB53. Initialize a separate line on each sender before announcing
    // global registration. Odd epochs cannot reach it before registration.
    const uint32_t alternate = get_write_ptr(53) + 16 * 64;
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(alternate), 0);
#elif defined(NEMO_MOE_EARLY_ODD)
    // The even heartbeat still waits on all sixteen receive credits.
    // Its peers cannot announce the midpoint until all ranks registered.
    // On this schedule, sender semaphore 7 has no competing user.
    static_assert(workers == 16 && links == 2 && payload_pages == 4 && NEMO_MOE_WINDOW == 128 && batch == 4);
    // With lead 28 the first complete batch still follows the even
    // pulse before we announce the midpoint. Both waits are unchanged.
    static_assert(NEMO_MOE_EARLY_ODD == 8 || NEMO_MOE_EARLY_ODD == 16 || NEMO_MOE_EARLY_ODD == 28);
    const uint32_t alternate = get_semaphore(7);
#endif
    for (uint32_t i = link; i < rows; i += links) {
#ifdef DSA_STATIC_TP
        // All 8 or 12 slots per DSA helper are disjoint. Register once
        // before sending any data. The next launch cannot reach registration
        // until every rank has sent data and thus cleared this barrier.
        static_assert(workers == 32 && links == 2 && payload_pages == 3 && NEMO_DSA_PUBLISH == 8);
        const uint32_t signal_row = i < links ? i : rows;
#else
        // Every burst waits before its first row. Optionally send the next
        // heartbeat while the previous burst still has a few rows to send.
#ifdef NEMO_HEARTBEAT_LEAD
        const uint32_t signal_row = i < links ? i : i + NEMO_HEARTBEAT_LEAD * links;
#elif defined(NEMO_MOE_EARLY_ODD)
        // Announce only the *second* burst early. Both 32-row waits
        // stay in place. A new window cannot send before all ranks
        // have retired the previous owner of its receive slots.
        constexpr uint32_t lead = NEMO_MOE_EARLY_ODD;
        const auto phase = (i / links) % (2 * burst);
        const uint32_t signal_row = phase == 0 ? i : (phase == burst - lead ? i + lead * links : rows);
#else
        const uint32_t signal_row = i;
#endif
#endif
        if (signal_row < rows && (signal_row / links) % burst == 0) {
#ifdef NEMO_MOE_SENDER_STALLS
            stamps.enter(signal_row);
#endif
#ifdef NEMO_GDP_CADENCE
            static_assert(links == 2 && workers == 32);
            stamps.wave(0, signal_row);
#endif
#ifdef NEMO_PROFILE
            // First and last quarters include startup and drain.
            if (signal_row % (rows / 4) < links) {
                stamps.mark(8 + signal_row / (rows / 4));
            }
            const uint32_t begin = stamps.cycles();
#endif
#ifdef NEMO_GDP_STREAM
            // Only enter the heartbeat for the next 128-row stripe after
            // every local receiver has consumed its previous generation.
            if (signal_row >= 512 && signal_row % 128 < links) {
                noc_semaphore_wait_min(registered, workers * (2 + (signal_row - 512) / 128));
            }
#elif defined(MOE_PAYLOAD)
            // Pair the existing cross-rank heartbeat with local credits.
            // Every worker has consumed window n before any sender on
            // any rank may overwrite its 16 receive slots in n+1.
            constexpr uint32_t window = NEMO_MOE_WINDOW;
#ifdef NEMO_HALF_CREDIT
            // A burst is exactly one half panel across the two links.
            // Sem5 counts registration plus second halves. Sem7 counts
            // first halves. The cross-rank heartbeat follows both waits.
            static_assert(window == 128 && links * burst == 64);
            if (i >= 256) {
                const uint32_t prior = (i - 256) / window;
                if (i % window < links) {
                    auto first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
                    noc_semaphore_wait_min(first, workers * (1 + prior));
                } else {
                    noc_semaphore_wait_min(registered, workers * (2 + prior));
                }
            }
#else
            if (i >= 256 && i % window < links) {
#ifdef NEMO_PAIR_TAIL
                // Consume credits separately so faster helpers cannot
                // advance another slot's barrier.
                constexpr auto odd = 7;
                const bool second = i % 256 >= window;
                auto credits = second ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(odd)) : registered;
                noc_semaphore_wait_min(credits, workers * (i / 256 + !second));
#else
                noc_semaphore_wait_min(registered, workers * (2 + (i - 256) / window));
#endif
            }
#endif
#endif
#ifdef NEMO_GDP_CADENCE
            stamps.wave(1, signal_row);
#endif
#ifdef NEMO_MOE_SENDER_STALLS
            stamps.credit();
#endif
#if defined(NEMO_HEARTBEAT_LEAD) || defined(NEMO_MOE_EARLY_ODD)
            const uint32_t barrier = (signal_row / links / burst) % 2 ? alternate : sync;
#else
            const uint32_t barrier = sync;
#endif
#ifdef NEMO_GDP_CAUSAL_TP
            // Keep the first global rendezvous and every local credit check.
            // On this streaming schedule the first CB15 pull for panel p
            // waits for all 32 W2 writers. They have each consumed all ranks
            // through p-d, with d=2 or 3. Those receives in turn required
            // every peer's W2 and hence every peer's consumes through p-2d.
            // The reuse distance of CB4 and CB53 is eight panels (> 2d).
            static_assert(workers == 32 && links == 2 && payload_pages == 3 && NEMO_GDP_PUBLISH == 8);
#if !defined(NEMO_LOCAL_W2) || !defined(NEMO_GDP_STREAM) || !defined(NEMO_ROW_READY) || !defined(NEMO_HEARTBEAT_LEAD)
#error Causal TP requires the direct streaming GDP sender
#endif
            if (signal_row < links)
#endif
            {
                for (uint32_t j = 0; j < 2; ++j) {
                    hdr[j]->to_chip_multicast(
                        tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(2 - j)});
                    hdr[j]->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                        safe_get_noc_addr(sx, sy, barrier, 0), 1, true});
                }
                fwd.wait_for_empty_write_slot();
                fwd.send_payload_flush_blocking_from_address((uint32_t)hdr[0], sizeof(PACKET_HEADER_TYPE));
                bwd.wait_for_empty_write_slot();
                bwd.send_payload_flush_blocking_from_address((uint32_t)hdr[1], sizeof(PACKET_HEADER_TYPE));
            }
#ifdef NEMO_MOE_SENDER_STALLS
            stamps.sent();
#endif
#if defined(NEMO_HEARTBEAT_LEAD) || defined(NEMO_MOE_EARLY_ODD)
#ifdef NEMO_PROFILE
            stamps.data[4] = stamps.data[4] + (stamps.cycles() - begin);
#endif
        }
        if ((i / links) % burst == 0) {
#ifdef NEMO_PROFILE
            const uint32_t begin = stamps.cycles();
#endif
            // A peer can issue p+1 before our wait for p finishes.
            // It cannot issue p+2 until it has received p+1 from us,
            // which requires our wait for p. Count each parity separately.
            const uint32_t epoch = i / links / burst;
            ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(epoch % 2 ? alternate : sync);
            const uint32_t arrived = 3 * (1 + epoch / 2);
            [[maybe_unused]] const bool last = (epoch + 2) * burst * links + link >= rows;
#else
            const uint32_t epoch = (i / links) / burst + 1;
            const uint32_t arrived = 3 * epoch;
#ifdef DSA_STATIC_TP
            constexpr bool last = true;
#else
            const bool last = epoch * burst * links + link >= rows;
#endif
#endif
#ifdef NEMO_MOE_SENDER_STALLS
            stamps.waiting(i);
#endif
#ifdef NEMO_GDP_CAUSAL_TP
            if (epoch == 0) {
                noc_semaphore_wait_min(ready, arrived);
                noc_semaphore_set(ready, 0);
            }
#else
            noc_semaphore_wait_min(ready, arrived);
#ifdef NEMO_MOE_SENDER_STALLS
            stamps.heartbeat();
#endif
            if (last) {
                noc_semaphore_set(ready, 0);
            }
#endif
#ifdef NEMO_MOE_LOCAL_DELIVERY
            // Authorize local delivery only after the original credits
            // and heartbeat. One record per 32 link rows. CB15 is the
            // return path and carries only completely delivered payloads.
            static_assert(workers == 16 && links == 2 && payload_bytes == 8192 && batch == 4);
            static_assert(NEMO_MOE_WINDOW == 128 && burst == 32);
            cb_reserve_back(30, 1);
            if (i < links) {
                auto route = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(30));
                route[0] = base;
                for (uint32_t j = 0; j < workers; ++j) {
                    route[1 + j] = get_arg_val<uint32_t>(5 + j);
                }
            }
            cb_push_back(30, 1);
#endif
#ifdef NEMO_PROFILE
            stamps.data[4] = stamps.data[4] + (stamps.cycles() - begin);
#endif
#ifdef NEMO_GDP_CADENCE
            stamps.wave(2, i);
#endif
        }
        uint32_t xy = get_arg_val<uint32_t>(5 + i % workers), x = xy >> 16, y = xy & 65535;
        uint32_t index = i / workers;
#if defined(MOE_PAYLOAD) || defined(NEMO_GDP_STREAM)
        index %= 16;
#endif
        uint32_t slot = base + index * 4 * payload_bytes;
#ifdef NEMO_MOE_HALF_RECEIVE
        // Only the destination counters change. Every 128-row grant,
        // 64-row heartbeat, packet and credit retains its position.
        static_assert(workers == 16 && links == 2 && payload_pages == 4 && NEMO_MOE_WINDOW == 128);
        uint32_t arrival = get_semaphore((i % 256) / 64);
#elif defined(MOE_PAYLOAD)
        uint32_t arrival = get_semaphore((i % 256) / NEMO_MOE_WINDOW);
#elif defined(NEMO_ROW_READY)
        uint32_t arrival = get_write_ptr(53) + index * 64;
#else
        uint32_t arrival = get_semaphore(5);
#endif
#ifdef NEMO_BATCH_PUBLISH
        const uint32_t row = (i / links) % batch;
        if (!row) {
            stamps.accumulate(5, [&]() { cb_wait_front(15, batch * payload_pages); });
        }
        local[row] = get_noc_addr(x, y, arrival);
        const uint32_t src = get_read_ptr(15) + row * payload_bytes;
#else
        stamps.accumulate(5, [&]() { cb_wait_front(15, payload_pages); });
        const uint32_t src = get_read_ptr(15);
#endif
#ifdef NEMO_GDP_CADENCE
        if (i % 64 < links) {
            stamps.wave(3, i);
        }
#endif
#if !defined(NEMO_LOCAL_W2) && !defined(NEMO_MOE_LOCAL_DELIVERY)
        noc_async_write(src, get_noc_addr(x, y, slot), payload_bytes);
#endif
        for (uint32_t offset = 0; offset < payload_bytes; offset += chunk) {
            uint32_t bytes = payload_bytes - offset < chunk ? payload_bytes - offset : chunk;
#if defined(NEMO_MOE_HEADERS) || defined(NEMO_GDP_HEADERS) || defined(DSA_STATIC_TP)
            // On the two *senders*, CB4 mirrors the address of each helper's
            // receive ring. Only helpers receive payloads. Use the sender's
            // private storage for disjoint packet headers. Heartbeats keep
            // the two packet-pool entries and their blocking send.
#ifdef DSA_STATIC_TP
            // A unique header per packet and direction for all 384 rows.
            constexpr bool persistent = true;
#elif defined(NEMO_GDP_HEADERS)
            static_assert(workers == 32 && links == 2 && NEMO_GDP_PUBLISH == 8 && payload_bytes == 6144);
            constexpr bool persistent = true;
#else
            static_assert(workers == 16 && links == 2 && NEMO_MOE_WINDOW == 128 && batch == 4 && payload_bytes == 8192);
            static_assert(NEMO_MOE_HEADERS == 1 || NEMO_MOE_HEADERS == 2);
            constexpr bool persistent = NEMO_MOE_HEADERS == 2;
#endif
            constexpr uint32_t parts = (payload_bytes + chunk - 1) / chunk;
#ifdef DSA_STATIC_TP
            constexpr uint32_t period = workers * 12;
#else
            constexpr uint32_t period = persistent ? workers * 16 : batch * links;
#endif
            static_assert(chunk >= 2048 && chunk % 2048 == 0);
#ifdef DSA_STATIC_TP
            static_assert(period / links * parts * 2 * sizeof(PACKET_HEADER_TYPE) <= 12 * 4 * payload_bytes);
#else
            static_assert(period / links * parts * 2 * sizeof(PACKET_HEADER_TYPE) <= 16 * 4 * payload_bytes);
#endif
            uint32_t packet = (i % period) / links * parts + offset / chunk;
            auto data = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(get_write_ptr(4)) + 2 * packet;
            volatile PACKET_HEADER_TYPE* pair[2] = {data, data + 1};
            // Persistent headers repeat after 256 MoE or 512 GDP rows.
            // Helper, slot, signal, size and direction are identical.
            // Otherwise rewrite only after the batch write barrier.
            if (!persistent || i < period) {
#else
            auto& pair = hdr;
            noc_async_writes_flushed();
            {
#endif
                const uint64_t dst = safe_get_noc_addr(x, y, slot + offset, 0);
                const uint64_t sem = safe_get_noc_addr(x, y, arrival, 0);
                for (uint32_t j = 0; j < 2; ++j) {
                    bool long_route = ((i / links) & 1) == j;
                    pair[j]->to_chip_multicast(
                        tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(1 + long_route)});
                    pair[j]->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, bytes);
                }
            }
#ifndef NEMO_GDP_DUPLEX
            fwd.wait_for_empty_write_slot();
            fwd.send_payload_without_header_non_blocking_from_address(src + offset, bytes);
            fwd.send_payload_flush_non_blocking_from_address((uint32_t)pair[0], sizeof(PACKET_HEADER_TYPE));
            bwd.wait_for_empty_write_slot();
            bwd.send_payload_without_header_non_blocking_from_address(src + offset, bytes);
            bwd.send_payload_flush_non_blocking_from_address((uint32_t)pair[1], sizeof(PACKET_HEADER_TYPE));
#endif
        }
#ifdef NEMO_GDP_DUPLEX
#if !defined(NEMO_GDP_HEADERS) || !defined(NEMO_LOCAL_W2) || !defined(NEMO_GDP_STREAM) || !defined(NEMO_ROW_READY)
#error Duplex progress requires direct GDP batches with persistent headers
#endif
        static_assert(batch == 8 && NEMO_HEARTBEAT_LEAD == 8 && links == 2);
        if (row + 1 == batch) {
            // Separate cursors keep FIFO order on each connection. Do
            // not hold up a ready direction for credits on its peer.
            // A batch never spans CB15 wrap, a header period or a pulse.
            constexpr uint32_t parts = (payload_bytes + chunk - 1) / chunk;
            constexpr uint32_t count = batch * parts;
            const uint32_t base_row = (i / links - row) % (workers * 16 / links);
            const auto headers =
                reinterpret_cast<volatile PACKET_HEADER_TYPE*>(get_write_ptr(4)) + 2 * base_row * parts;
            const uint32_t data = src - row * payload_bytes;
            auto issue = [&](auto& connection, uint32_t lane, uint32_t& next) {
                if (next < count && connection.template edm_has_space_for_packet<1>()) {
                    const uint32_t off = next % parts * chunk;
                    const uint32_t len = payload_bytes - off < chunk ? payload_bytes - off : chunk;
                    const uint32_t ptr = data + next / parts * payload_bytes + off;
                    const uint32_t header = (uint32_t)(headers + 2 * next + lane);
                    connection.send_payload_without_header_non_blocking_from_address(ptr, len);
                    connection.send_payload_flush_non_blocking_from_address(header, sizeof(PACKET_HEADER_TYPE));
                    ++next;
                }
            };
            uint32_t forward = 0, backward = 0;
            while (forward < count || backward < count) {
                issue(fwd, 0, forward);
                issue(bwd, 1, backward);
            }
        }
#endif
#ifdef NEMO_BATCH_PUBLISH
        if (row + 1 == batch) {
            // Even with W2 already in the receive slot, the fabric
            // payloads must drain before CB15 can be reused.
            stamps.accumulate(6, [&]() { noc_async_write_barrier(); });
            for (uint32_t j = 0; j < batch; ++j) {
                noc_semaphore_inc(local[j], 1);
            }
            cb_pop_front(15, batch * payload_pages);
#ifdef NEMO_MOE_SENDER_STALLS
            if ((i / links + 1) % 64 == 0) {
                stamps.end();
            }
#endif
        }
#else
        stamps.accumulate(6, [&]() { noc_async_write_barrier(); });
        noc_semaphore_inc(get_noc_addr(x, y, arrival), 1);
        cb_pop_front(15, payload_pages);
#endif
#ifdef NEMO_GDP_CADENCE
        if (i % 64 + links >= 64) {
            stamps.wave(4, i);
        }
#endif
    }
    noc_async_atomic_barrier();
    stamps.mark(2);
    fabric.close();
#ifdef NEMO_MOE_SENDER_STALLS
    stamps.flush(link);
#endif
#ifdef NEMO_PROFILE
    stamps.mark(3);
    stamps.write(TensorAccessorArgs<4>(), 80 + link);
#ifdef NEMO_GDP_CADENCE
    stamps.save_waves(TensorAccessorArgs<4>(), 66 + link, 5);
#endif
#endif
}
